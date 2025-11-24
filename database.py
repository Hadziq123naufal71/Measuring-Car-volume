import mysql.connector
import json
import os

class DatabaseManager:
    def __init__(self):
        # Config database - sesuaikan dengan setting MySQL Anda
        self.config = {
            'host': 'localhost',
            'user': 'root',      # Ganti jika berbeda
            'password': '',      # Isi password MySQL Anda
            'database': 'dishub_pju',
            'port': 3306
        }
        self.connection = None
        self.connect()
    
    def connect(self):
        """Establish database connection"""
        try:
            self.connection = mysql.connector.connect(**self.config)
            print("✅ Connected to database successfully!")
            return True
        except mysql.connector.Error as e:
            print(f"❌ Database connection error: {e}")
            self.connection = None
            return False
    
    def get_connection(self):
        """Get database connection, reconnect if necessary"""
        if self.connection is None or not self.connection.is_connected():
            return self.connect()
        return self.connection
    
    def test_connection(self):
        """Test database connection"""
        try:
            conn = self.get_connection()
            if conn and conn.is_connected():
                cursor = conn.cursor()
                cursor.execute("SELECT 1")
                cursor.close()
                return True
            return False
        except:
            return False
    
    def get_all_vehicles(self):
        """Get all vehicles from database"""
        conn = self.get_connection()
        if conn is None:
            return []
        
        try:
            cursor = conn.cursor(dictionary=True)
            
            # Coba beberapa kemungkinan nama kolom
            query = """
                SELECT 
                    id,
                    COALESCE(merk, merek, nama, model) as merk,
                    COALESCE(tipe, jenis, model) as tipe,
                    COALESCE(panjang, length, pjg) as panjang,
                    COALESCE(lebar, width, lb) as lebar, 
                    COALESCE(tinggi, height, tggi) as tinggi,
                    COALESCE(wheelbase, jarak_sumbu, wheel_base) as wheelbase,
                    COALESCE(jenis_kendaraan, jenis, type) as jenis_kendaraan
                FROM tbl_kendaraan_srut_master 
                ORDER BY id DESC 
                LIMIT 100
            """
            
            cursor.execute(query)
            vehicles = cursor.fetchall()
            cursor.close()
            
            # Convert numeric values
            for vehicle in vehicles:
                for field in ['panjang', 'lebar', 'tinggi', 'wheelbase']:
                    if vehicle.get(field):
                        try:
                            vehicle[field] = float(vehicle[field])
                        except (ValueError, TypeError):
                            vehicle[field] = 0.0
            
            return vehicles
            
        except mysql.connector.Error as e:
            print(f"❌ Error fetching vehicles: {e}")
            return []
    
    def get_vehicle_by_merk_tipe(self, merk, tipe):
        """Check if vehicle exists by merk and tipe"""
        conn = self.get_connection()
        if conn is None:
            return None
        
        try:
            cursor = conn.cursor(dictionary=True)
            query = """
                SELECT id FROM tbl_kendaraan_srut_master 
                WHERE (merk = %s OR merek = %s) AND (tipe = %s OR jenis = %s)
                LIMIT 1
            """
            cursor.execute(query, (merk, merk, tipe, tipe))
            result = cursor.fetchone()
            cursor.close()
            return result
        except:
            return None
    
    def add_vehicle(self, vehicle_data):
        """Add vehicle to database"""
        conn = self.get_connection()
        if conn is None:
            return False
        
        try:
            cursor = conn.cursor()
            
            # Coba insert dengan berbagai kemungkinan kolom
            query = """
                INSERT INTO tbl_kendaraan_srut_master 
                (merk, tipe, panjang, lebar, tinggi, wheelbase, jenis_kendaraan, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, NOW())
            """
            
            values = (
                vehicle_data['merk'],
                vehicle_data['tipe'],
                vehicle_data['panjang'],
                vehicle_data['lebar'],
                vehicle_data['tinggi'],
                vehicle_data['wheelbase'],
                vehicle_data.get('jenis_kendaraan', 'Mobil Penumpang')
            )
            
            cursor.execute(query, values)
            conn.commit()
            cursor.close()
            return True
            
        except mysql.connector.Error as e:
            print(f"❌ Error adding vehicle to database: {e}")
            return False

# Global database instance
db_manager = DatabaseManager()